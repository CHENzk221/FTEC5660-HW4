"""Synthetic seat-allocation tests. Score and prompt semantics come from frozen V5."""
import ast
import os
import unittest
from unittest.mock import Mock, patch

import run_ablation as ab

os.environ["PYTHON_DOTENV_DISABLED"] = "1"
parent = ab.load_candidate(ab.materialize("V5"))
child = ab.load_candidate(ab.materialize("V6"))

A, B, C = "Copper Wren Ltd.", "Copper Wave Inc.", "Garnet Jet plc"
PAIR = "Which had more assets: Copper Wren or Copper Wave?"


def pool(issuers):
    return [child.Document(page_content=f"Memo {i}: Copper Wave is a peer of Copper Wren.",
                           metadata={"company": issuer, "source": str(i), "doc_type": "letter",
                                     "fiscal_year": 2038}) for i, issuer in enumerate(issuers)]


def selection(chunks, question, scores=None, version=child):
    model = Mock()
    model.get_scores.return_value = scores if scores is not None else list(range(len(chunks), 0, -1))
    docs = version.retrieve((chunks, model), question)
    identities = [id(c) for c in chunks]
    model.get_scores.assert_called_once_with(question.lower().split())
    return [identities.index(id(c)) for c in docs]


class PairSelectionTests(unittest.TestCase):
    def test_reserved_and_open_seat_follow_parent_scores(self):
        chunks = pool([A]*6+[B]*4)
        self.assertEqual(selection(chunks, PAIR), [0,1,2,6,7])
        self.assertEqual(selection(chunks, PAIR, [1]*6+[20]*4), [6,7,8,0,1])

    def test_balanced_parent_is_retained(self):
        chunks = pool([B,A,B,A,A,A,B])
        self.assertEqual(selection(chunks, PAIR), selection(chunks, PAIR, version=parent))

    def test_sparse_issuer_returns_unused_seat(self):
        chunks = pool([A]*6+[B])
        self.assertEqual(selection(chunks, PAIR), [0,1,2,3,6])

    def test_under_five_and_repeated_object(self):
        chunks = pool([A,A,B])
        self.assertEqual(selection(chunks, PAIR), [0,1,2])
        self.assertEqual(selection(chunks + [chunks[0]], PAIR), [0,1,2])

    def test_gaps_negative_scores_and_ties(self):
        chunks = pool([A]*5+[B]*3)
        for scores in ([0]*8, [-1]*5+[-999]*3, [1e9]*5+[0]*3):
            self.assertEqual(selection(chunks, PAIR, scores), [0,1,2,5,6])

    def test_distinct_subjects_and_legal_suffixes(self):
        chunks = pool([A]*5+[B]*3+[C])
        q = "Which had more assets: Copper Wren Ltd. or Copper Wave Inc.?"
        self.assertEqual(selection(chunks, q), [0,1,2,5,6])

    def test_single_unknown_partial_and_repeated_retain_v5(self):
        chunks = pool([A]*5+[B]*3)
        for q in ("What income did Copper Wren report?", "What income did Dune Wind report?",
                  "Which was larger: Copper Wren or Dune Wind?", "Which was larger: Copper Wren or Copper Wren Ltd.?",
                  "What is the total?", ""):
            self.assertEqual(selection(chunks,q), selection(chunks,q,version=parent), q)

    def test_ambiguous_legal_forms_retain_parent(self):
        chunks = pool([A]*5+[B]*3+["Copper Wren Inc."])
        self.assertIsNone(child._issuer_scope(chunks,PAIR)[0])
        self.assertEqual(selection(chunks,PAIR), selection(chunks,PAIR,version=parent))

    def test_three_names_and_incomplete_longer_parse(self):
        chunks = pool([A]*6+[B]*4+[C]*4)
        for q in ("Compare Copper Wren, Copper Wave and Garnet Jet.",
                  "Compare Garnet Jet and Copper Wren or Copper Wave.",
                  "Which is largest: Garnet Jet or Copper Wren or Copper Wave?"):
            self.assertEqual(selection(chunks,q), selection(chunks,q,version=parent), q)
        self.assertFalse(child._two_issuer_choice(PAIR,[A,B,C]))

    def test_four_chunks_needed_from_one_side_can_be_displaced(self):
        chunks = pool([A]*4+[B]*3)
        self.assertIn(3, selection(chunks, PAIR, version=parent))
        self.assertNotIn(3, selection(chunks, PAIR))

    def test_never_use_model_or_labels_in_selection(self):
        chunks = pool([A]*5+[C]*8+[B]*2)
        with patch("builtins.open",side_effect=AssertionError), patch.object(child,"make_llm",side_effect=AssertionError):
            self.assertEqual(selection(chunks, PAIR), [0,1,2,13,14])

    def test_frozen_functions_and_historical_shell(self):
        def functions(version):
            return {n.name:ast.dump(n) for n in ast.parse(ab.materialize(version)).body if isinstance(n, ast.FunctionDef)}
        old, new = functions("V5"), functions("V6")
        self.assertEqual({name for name in old if old[name]!=new[name]}, {"retrieve"})
        self.assertEqual(new.keys()-old.keys(), {"_two_issuer_choice","_allocate_pair"})
        for version in ab.VERSIONS:
            self.assertEqual(ab.protected(ab.materialize(version)), ab.protected(ab.materialize("V5")))
