"""Structure-aware chunking contracts, exercised against a frozen student snapshot."""
import ast
import os
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ["PYTHON_DOTENV_DISABLED"] = "1"
import run_ablation as ab

hw = ab.load_candidate(ab.materialize("V2"))


def report(body, company="Tide Vale plc"):
    return f"<title>{company} | Annual Report 2031</title><h1>{company}</h1><p>Annual Report 2031</p>{body}"


def chunks(body):
    return [c.page_content for c in hw.chunk_document("test.html", report(body))]


def table(rows, caption="Operating costs (GBP thousands)"):
    return (f"<table><caption>{caption}</caption><thead><tr><th></th><th>FY2031A</th></tr></thead><tbody>"
            + "".join(f"<tr><td>{k}</td><td>{v}</td></tr>" for k,v in rows)
            + "</tbody></table>")


class StructureTests(unittest.TestCase):
    def test_different_sections_separate_short_paragraphs_merge(self):
        texts = chunks("<h2>Trading</h2><p>Orders rose.</p><p>Receipts fell.</p><h2>People</h2><p>Ada joined.</p>")
        first = next(t for t in texts if "Orders rose." in t)
        self.assertTrue(all(s in first for s in ("Trading","Receipts fell.")))
        self.assertNotIn("Ada joined.",first)
        self.assertIn("People",next(t for t in texts if "Ada joined." in t))

    def test_nested_headings_and_consecutive_empty_sections(self):
        texts = chunks("<h2>Finance</h2><h3>Cash</h3><p>A balance.</p><h3>Empty</h3>"
                       "<h3>Loans</h3><p>A maturity.</p><h2>Final note</h2>")
        loans = next(t for t in texts if "A maturity." in t)
        self.assertIn("Finance",loans)
        self.assertIn("Loans",loans)
        self.assertNotIn("A balance.",loans)
        self.assertTrue(all(s in "\n".join(texts) for s in ("Empty","Final note","Cash")))

    def test_table_isolated_and_cap_repeated_without_splitting_rows(self):
        rows=[(f"Regional line {i}", f"({i},135.50)") for i in range(130)]
        texts=chunks("<h2>Disclosures</h2><p>Before narrative.</p>"+table(rows)+"<p>After narrative.</p>")
        parts=[t for t in texts if "Regional line" in t]
        self.assertGreater(len(parts),1)
        self.assertTrue(all("Operating costs (GBP thousands)" in t and "Before narrative." not in t
                            and "After narrative." not in t and len(t)<=1500 for t in parts))
        for label,value in rows:
            line=f"{label} | FY2031A: {value}"
            self.assertEqual(sum(line in t.splitlines() for t in parts),1)

    def test_oversize_table_cell_has_lossless_character_fallback(self):
        value="@"*1600+"%"*1700
        texts=chunks("<h2>Exhibits</h2>"+table([("Detail",value)]))
        parts=[t for t in texts if "@" in t or "%" in t]
        self.assertGreater(len(parts),1)
        self.assertTrue(all(len(t)<=1500 and "Operating costs (GBP thousands)" in t for t in parts))
        self.assertTrue(any("@%" in t for t in parts))
        self.assertGreaterEqual(sum(t.count("@") for t in parts),1600)
        self.assertGreaterEqual(sum(t.count("%") for t in parts),1700)

    def test_long_paragraph_parent_heading_and_no_word_loss(self):
        words=[f"word{j}" for j in range(850)]
        texts=chunks("<h2>Review</h2><h3>Industry</h3><p>"+" ".join(words)+"</p>")
        parts=[t for t in texts if "word" in t]
        self.assertGreater(len(parts),1)
        self.assertTrue(all("Industry" in t and len(t)<=1500 for t in parts))
        self.assertEqual(set(" ".join(parts).split())-{"Industry","Review"},set(words))

    def test_prose_without_section_headings_preserves_inline_text(self):
        body="<div>Outside <b>figures</b>.</div><p>New CFO is <em>Ada Vale</em>, replacing Bo Ren.</p><ul><li>1,923.70</li></ul>"
        docs=hw.chunk_document("opaque.html",report(body))
        text="\n".join(d.page_content for d in docs)
        for value in ("Outside figures.","New CFO is Ada Vale, replacing Bo Ren.","1,923.70"):
            self.assertIn(value,text)
        self.assertTrue(all(d.metadata==dict(source="opaque.html",company="Tide Vale plc",doc_type="annual_report",fiscal_year=2031) for d in docs))

    def test_blank_or_unidentifiable_document(self):
        self.assertEqual(hw.chunk_document("empty","  \n "),[])
        with self.assertRaises(ValueError):
            hw.chunk_document("bad","<p>Report without identity</p>")
        self.assertIn("Mended", "\n".join(chunks("<h2>Appendix</h2><p>Mended")))

    def test_long_caption_no_invented_text_and_no_cross_document_state(self):
        cap=" ".join(f"unit{i}" for i in range(340))
        first=chunks(table([("Test","99")],cap))
        self.assertTrue(all(len(t)<=1500 for t in first))
        self.assertTrue(set(cap.split())<=set("\n".join(first).split()))
        second=chunks("<h2>Blue</h2><p>New item.</p>")
        self.assertFalse(any("unit1" in t or "Test" in t for t in second))

    def test_prediction_without_labels_network_or_models(self):
        with patch.object(Path,"open",side_effect=AssertionError("unexpected file access")), \
             patch.object(hw,"_chat",side_effect=AssertionError("model")), \
             patch.object(hw,"make_llm",side_effect=AssertionError("model")), \
             patch.object(hw,"generate",side_effect=AssertionError("generation")):
            pred=ab.predict(hw,{"x":report("<h2>Board</h2><p>Real words.</p>")},{"q":"board"})
        originals=pred["by_file"]["x"]
        self.assertTrue(all(any(c is d for d in originals) for c in pred["rankings"]["q"]))
        self.assertEqual(pred["parsed"]["q"],{})

    def test_frozen_versions_and_controlled_variable(self):
        for version,pin in (("B0","1285fb6ba6e329b5b71a9d7b54c78cb3bd6a2fc439a8a2d2eee642fb9c368d07"),
                            ("V1","9f289eb861aca992da78e0058596a523338a49616a5be4608c38876026d5b4e8")):
            self.assertEqual(ab.digest(ab.materialize(version)),pin)
        v1,v2=[ab.materialize(n) for n in ("V1","V2")]
        self.assertEqual(ab.protected(v1),ab.protected(v2))
        self.assertEqual(len(ab.protected(v2)),20449)
        def definitions(source):
            s=source.decode()
            return {n.name:ast.get_source_segment(s,n) for n in ast.parse(s).body if isinstance(n,ast.FunctionDef)}
        before,after=definitions(v1),definitions(v2)
        for name in before.keys()-{"chunk_document"}:
            self.assertEqual(before[name],after[name],name)
        self.assertNotEqual(before["chunk_document"],after["chunk_document"])

if __name__=="__main__":
    unittest.main()
