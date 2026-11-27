"""Metadata scope is the only change; keep whole-corpus BM25 statistics."""
import ast
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import run_ablation as ab

os.environ["PYTHON_DOTENV_DISABLED"]="1"
hw=ab.load_candidate(ab.materialize("V3b"))
a=ab.load_candidate(ab.materialize("V3a"))


def doc(company, text, source="issuer.html"):
    return hw.Document(page_content=text,metadata={"company":company,"source":source})


class IdentityTests(unittest.TestCase):
    def setUp(self):
        self.cs=[doc("Vale Crane Inc.","margin"),doc("Vale Grain Inc.","margin margin"),
                 doc("Red Peak plc","peer comparison Vale Crane Inc. margin"),
                 doc("Vale Crane Inc.","less common"),doc("Vale Grain Inc.","value")]
        self.index=hw.build_index(self.cs)

    def test_single_similar_names_metadata_only(self):
        r=hw.retrieve(self.index,"What was Vale Crane's margin?")
        self.assertEqual({d.metadata["company"] for d in r},{"Vale Crane Inc."})
        self.assertEqual(len(r),2)

    def test_unknown_spelling_is_not_fuzzy_corrected(self):
        q="What was Vale Cranes' revenue?"
        self.assertEqual(hw._issuer_scope(self.cs,q),(None,"unknown_or_partial"))
        self.assertEqual(hw.retrieve(self.index,q),a.retrieve(self.index,q))

    def test_union_global_order_and_original_objects(self):
        q="Which had higher margins: Vale Grain or Red Peak?"
        allowed={"Vale Grain Inc.","Red Peak plc"}
        self.assertEqual(hw._issuer_scope(self.cs,q),(allowed,"union"))
        scores=self.index[1].get_scores(q.lower().split())
        order=sorted(range(len(self.cs)),key=scores.__getitem__,reverse=True)
        expected=[self.cs[i] for i in order if self.cs[i].metadata["company"] in allowed][:5]
        self.assertEqual(list(map(id,hw.retrieve(self.index,q))),list(map(id,expected)))

    def test_one_unknown_comparison_and_empty_parse(self):
        for q in ("Which was larger: Vale Grain or Doubt Bay?", "How much?", ""):
            self.assertIsNone(hw._issuer_scope(self.cs,q)[0])
            self.assertEqual(hw.retrieve(self.index,q),a.retrieve(self.index,q))
        self.assertEqual(hw.retrieve(hw.build_index([]),"Where is Doubt Bay based?"),[])

    def test_suffix_punctuation_and_canonical_collision(self):
        cs=[doc("Sun-Wave Ltd.","a"),doc("Sun-Wave PLC","b")]
        self.assertEqual(hw._issuer_scope(cs,"Where is Sun-Wave based?"),(None,"ambiguous"))
        self.assertEqual(hw._issuer_scope(cs,"Where is SUN-WAVE Limited headquartered?")[0],{"Sun-Wave Ltd."})
        self.assertIsNone(hw._issuer_scope(cs[:1],"Where is Sun-Wave Inc. based?")[0])
        self.assertEqual(hw._issuer_scope(cs[:1],"Where is Sun Wave based?")[0],{"Sun-Wave Ltd."})
        cs.append(doc("Sun Wave Ltd.","c"))
        self.assertIsNone(hw._issuer_scope(cs,"Where is Sun.Wave based?")[0])
        self.assertNotEqual(hw._issuer_identity("Oak Corporation Services")[0],hw._issuer_identity("Oak Services")[0])

    def test_peer_table_evidence_can_be_excluded(self):
        cs=[doc("Pale Peak","Income omitted","own.html"),
            doc("Slate Mill","Peer comparison: Pale Peak | operating income: 719.4","peer.html")]
        q="What was Pale Peak's operating income?"
        label={"evidence":[[["peer.html","719.4"]]]}
        index=hw.build_index(cs)
        self.assertTrue(hw.retrieval_hit(a.retrieve(index,q),label))
        self.assertFalse(hw.retrieval_hit(hw.retrieve(index,q),label))

    def test_one_company_may_take_all_five_in_union(self):
        cs=[doc("Vale Grain","credit") for _ in range(6)]+[doc("Red Peak","credit")]
        q="Which was larger: Vale Grain or Red Peak?"
        r=hw.retrieve(hw.build_index(cs),q)
        self.assertEqual(list(map(id,r)),list(map(id,cs[:5])))

    def test_no_model_file_access_or_previous_corpus_state(self):
        with patch.object(Path,"open",side_effect=AssertionError("file access")), \
             patch.object(hw,"make_llm",side_effect=AssertionError("LLM")):
            q="Where is Vale Grain based?"
            self.assertIsNotNone(hw._issuer_scope(self.cs,q)[0])
            self.assertIsNone(hw._issuer_scope([doc("Pale Peak","note")],q)[0])
            self.assertTrue(hw.retrieve(self.index,q))

    def test_frozen_parents_and_protected_region(self):
        def functions(src):
            t=src.decode()
            return {n.name:ast.get_source_segment(t,n) for n in ast.parse(t).body if isinstance(n,ast.FunctionDef)}
        p,b=ab.materialize("V3a"),ab.materialize("V3b")
        old,new=functions(p),functions(b)
        for f in old.keys()-{"retrieve"}:
            self.assertEqual(old[f],new[f],f)
        for v in ("B0","V1","V2","V3a","V3b"):
            self.assertEqual(ab.digest(ab.protected(ab.materialize(v))),ab.PROTECTED_SHA)
        self.assertEqual(len(ab.protected(b)),20449)
