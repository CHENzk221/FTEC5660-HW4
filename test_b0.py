"""Offline B0 contract and provenance tests. Run with python -m unittest -v test_b0."""
import hashlib
import os
import csv
import io
import sys
import tempfile
from contextlib import redirect_stdout
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ["PYTHON_DOTENV_DISABLED"] = "1"
from bs4 import BeautifulSoup
from rank_bm25 import BM25Okapi

import run_ablation as ab

hw = ab.load_candidate(ab.materialize("B0"))


def report(name="Long Shore Inc.", heading="Annual Report 2030", body="fact"):
    return f"<html><body><h1>{name}</h1>\n<h2>{heading}</h2>\n<p>{body}</p></body></html>"


class BaselineTests(unittest.TestCase):
    def check_metadata(self, name, heading, kind, company):
        doc = hw.chunk_document("unrelated.html", report(name, heading, "Published 2031"))[0]
        self.assertEqual(doc.metadata, dict(source="unrelated.html", company=company,
                                            fiscal_year=2030, doc_type=kind))

    def test_annual_report(self):
        self.check_metadata("Amber Lake plc", "Annual Report 2030", "annual_report", "Amber Lake plc")

    def test_call_report_year(self):
        self.check_metadata("Gale Ltd. (HKEX: 1234)", "Fourth Quarter and Full Year 2030 Earnings Conference Call",
                            "earnings_call", "Gale Ltd.")

    def test_broker_subject_and_review_year(self):
        self.check_metadata("Cedar Corp. (CDR)", "FY2030 results review: FY2031 outlook",
                            "research_report", "Cedar Corp.")

    def test_raw_tables_and_no_conversion_during_chunking(self):
        table = "<table><caption>Units</caption><tr><td>Net</td><td>123</td></tr></table>"
        html = report(body=table)
        self.assertEqual(hw.table_to_text(table), BeautifulSoup(table, "lxml").get_text())
        with patch.object(hw, "table_to_text", side_effect=AssertionError):
            self.assertEqual(hw.chunk_document("x", html)[0].page_content,
                             BeautifulSoup(html, "lxml").get_text().strip())

    def test_chunk_size_and_source_substrings(self):
        for name in ("Opal", "Amber"):
            html = report(name, body=(name + "8" * 1600 + " ") * 4)
            raw = BeautifulSoup(html, "lxml").get_text()
            chunks = hw.chunk_document(name, html)
            self.assertGreater(len(chunks), 1)
            for c in chunks:
                self.assertLessEqual(len(c.page_content), 1500)
                self.assertIn(c.page_content, raw)
                self.assertEqual(c.metadata["source"], name)

    def test_public_chunk_provenance(self):
        for name, html in hw.load_corpus(ab.ROOT / "public_test" / "corpus").items():
            raw = BeautifulSoup(html, "lxml").get_text()
            chunks = hw.chunk_document(name, html)
            self.assertTrue(chunks)
            for chunk in chunks:
                self.assertEqual(chunk.metadata["source"], name)
                self.assertIn(chunk.page_content, raw)
                self.assertLessEqual(len(chunk.page_content), hw.MAX_CHUNK_CHARS)

    def test_empty_corpus(self):
        self.assertEqual(hw.retrieve(hw.build_index([]), "anything"), [])

    def test_stable_top_five_and_no_abstention(self):
        docs = [hw.Document(page_content=f"word{i}") for i in range(8)]
        index = hw.build_index(docs)
        for _ in range(2):
            self.assertEqual([id(c) for c in hw.retrieve(index, "absent")], list(map(id, docs[:5])))

    def test_ranking_matches_reference_bm25(self):
        texts = ["Price, price, RED", "PRICE", "blue price", "red", "green!", "red green", "no"]
        docs = [hw.Document(page_content=s) for s in texts]
        model = BM25Okapi([s.lower().split() for s in texts])
        scores = model.get_scores("PRICE, red".lower().split())
        order = sorted(range(len(docs)), key=scores.__getitem__, reverse=True)
        with patch.object(hw, "parse_query", side_effect=AssertionError):
            got = hw.retrieve(hw.build_index(docs), "PRICE, red")
        self.assertEqual(list(map(id, got)), [id(docs[i]) for i in order[:5]])

    def test_placeholder_with_teacher_scorer(self):
        parsed = hw.parse_query("Where is an unknown company?")
        self.assertEqual(parsed, {})
        self.assertEqual(hw.parse_score(parsed, {"query": dict(companies=["New Co"], fiscal_year=None,
                                                                doc_type="annual_report")}), 0)

    def test_fewer_than_five(self):
        doc = hw.Document(page_content="single record")
        self.assertIs(hw.retrieve(hw.build_index([doc]), "missing")[0], doc)


class FrameworkTests(unittest.TestCase):
    def test_snapshot_rebuild_and_tamper_detection(self):
        source = ab.materialize("B0")
        self.assertEqual(hashlib.sha256(ab.protected(source)).hexdigest(), ab.PROTECTED_SHA)
        self.assertIn(b"BM25Okapi", source)
        with self.assertRaises(ValueError):
            ab.verify_shell(source + b" ")

    def test_prediction_has_no_label_file_dependency(self):
        with patch.object(Path, "open", side_effect=AssertionError("unexpected disk access")), \
             patch.object(hw, "generate", side_effect=AssertionError("generation attempted")), \
             patch.object(hw, "_chat", side_effect=AssertionError("model attempted")):
            out = ab.predict(hw, {"anon.html": report()}, {"test": "undisclosed"})
        self.assertTrue(out["rankings"]["test"][0].page_content)

    def test_teacher_runner_accepts_placeholder(self):
        # Empty corpus reaches the original generator's local empty-context branch.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "corpus").mkdir()
            (root / "questions.json").write_text('{"sample":"Who?"}')
            out = root / "synthetic_offline.csv"
            argv = ["hw4.py", "--data-folder", tmp, "--output", str(out)]
            with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()), \
                 patch.object(hw, "_chat", side_effect=AssertionError("model attempted")) as model:
                hw.main()
            model.assert_not_called()
            with out.open() as f:
                self.assertEqual(next(csv.DictReader(f))["parsed"], "{}")

    def test_offline_policy(self):
        for event, args in (("open", ("/tmp/.env",)), ("socket.connect", ()), ("socket.getaddrinfo", ())):
            with self.assertRaises(PermissionError):
                ab.offline_guard(event, args)
        with self.assertRaises(PermissionError):
            ab.prediction_guard("open", ("/data/ground_truth.json",))

if __name__ == "__main__":
    unittest.main()
